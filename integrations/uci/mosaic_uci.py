#!/usr/bin/env python3
"""MOSAIC v1.0.0 Universal Chess Interface (UCI) Protocol Adapter.

Enables interactive human and engine play against the certified MOSAIC v1.0.0
chess intelligence through standard desktop chess GUIs (BanksiaGUI, Arena, Cutechess, etc.).

Strict constraints:
- Preserves certified model checkpoint byte-for-byte.
- Zero retraining, zero fine-tuning, zero architecture modifications.
- Zero external engine dependencies (no Stockfish/Lc0 fallbacks).
- Protocol stdout is strictly isolated for valid UCI messages.
- Diagnostic logs and exceptions are routed exclusively to stderr and optional log file.
"""

import argparse
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import chess

# Default paths in MOSAIC repository
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROTECTED_DIR = PROJECT_ROOT / "dist" / "protected_staging"
RELEASE_DIR = PROJECT_ROOT / "releases" / "mosaic-v1.0.0"

# Configure logger (strictly to stderr or file, NEVER stdout)
logger = logging.getLogger("mosaic_uci")


class UciLogger:
    """Manages dedicated logging to stderr and optional rotating log file."""

    @staticmethod
    def setup(log_file: Optional[Path] = None, debug: bool = False):
        level = logging.DEBUG if debug else logging.INFO
        logger.setLevel(level)
        logger.handlers.clear()

        # Stderr handler
        formatter = logging.Formatter("[MOSAIC-UCI %(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
        err_handler = logging.StreamHandler(sys.stderr)
        err_handler.setLevel(level)
        err_handler.setFormatter(formatter)
        logger.addHandler(err_handler)

        # File handler if requested
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)


class MosaicEngineWrapper:
    """Encapsulates loading and move selection across available MOSAIC engines."""

    def __init__(self, source_type: str = "protected", custom_dir: Optional[Path] = None):
        self.source_type = source_type.lower()
        self.custom_dir = custom_dir
        self.engine: Any = None
        self.load_engine()

    def load_engine(self):
        """Loads engine instance according to configured source."""
        t0 = time.perf_counter()
        if self.custom_dir and self.custom_dir.exists():
            target_dir = self.custom_dir
        elif self.source_type == "protected" and PROTECTED_DIR.exists():
            target_dir = PROTECTED_DIR
        elif self.source_type == "release" and RELEASE_DIR.exists():
            target_dir = RELEASE_DIR
        elif PROTECTED_DIR.exists():
            target_dir = PROTECTED_DIR
            self.source_type = "protected"
        elif RELEASE_DIR.exists():
            target_dir = RELEASE_DIR
            self.source_type = "release"
        else:
            raise FileNotFoundError(f"Neither protected staging ({PROTECTED_DIR}) nor release ({RELEASE_DIR}) found.")

        logger.info(f"Loading MOSAIC engine from: {target_dir} (source: {self.source_type})")

        if (target_dir / "mosaic_engine.py").exists():
            sys.path.insert(0, str(target_dir))
            import mosaic_engine as pe
            self.engine = pe.MosaicEngine.load_default(base_dir=target_dir)
            self.engine_kind = "standalone_compiled"
        elif (target_dir / "src" / "mosaic_v1_engine.py").exists():
            sys.path.insert(0, str(PROJECT_ROOT))
            sys.path.insert(0, str(target_dir / "src"))
            import mosaic_v1_engine as re
            self.engine = re.MosaicEngine.load_default(base_dir=target_dir)
            self.engine_kind = "release_py"
        else:
            raise RuntimeError(f"Unrecognized engine layout in {target_dir}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(f"MOSAIC v1.0.0 initialized successfully in {elapsed_ms:.1f}ms (kind: {self.engine_kind})")

    def select_move(self, board: chess.Board, max_candidates: int = 5) -> Dict[str, Any]:
        """Performs move selection with strict error and legality containment."""
        if board.is_game_over() or not list(board.legal_moves):
            return {
                "move_uci": None,
                "san": None,
                "is_game_over": True,
                "latency_ms": 0.0,
            }

        try:
            if self.engine_kind == "standalone_compiled":
                res = self.engine.select_move(board, max_candidates=max_candidates)
            else:
                res = self.engine.select_move(board)
            return res
        except Exception as e:
            logger.error(f"Error during move selection: {e}", exc_info=True)
            # Safe legal move fallback strictly from board.legal_moves (NO external engine)
            legal = list(board.legal_moves)
            fallback_uci = legal[0].uci() if legal else None
            return {
                "move_uci": fallback_uci,
                "san": board.san(chess.Move.from_uci(fallback_uci)) if fallback_uci else None,
                "latency_ms": 0.0,
                "error": str(e),
            }


class MosaicUciHandler:
    """State machine and command processor for the UCI protocol."""

    def __init__(self, engine_wrapper: MosaicEngineWrapper):
        self.wrapper = engine_wrapper
        self.board = chess.Board()
        self.max_candidates = 5
        self.lock = threading.Lock()
        self.search_thread: Optional[threading.Thread] = None
        self.stop_signal = threading.Event()

    def send_line(self, line: str):
        """Emits a single line strictly to stdout followed by flush."""
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    def handle_uci(self, args: List[str]):
        """Responds to 'uci' command with engine identity and supported options."""
        self.send_line("id name MOSAIC v1.0.0")
        self.send_line("id author MOSAIC Research Team (DeepMind & Open Source)")
        self.send_line("option name MaxCandidates type spin default 5 min 1 max 20")
        self.send_line("option name EngineSource type combo default Protected var Protected var Release")
        self.send_line("uciok")

    def handle_isready(self, args: List[str]):
        """Responds to 'isready' command."""
        self.send_line("readyok")

    def handle_setoption(self, args: List[str]):
        """Handles 'setoption name <name> [value <val>]'."""
        if len(args) < 2 or args[0].lower() != "name":
            return

        # Find option name and optional value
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

        if opt_name == "maxcandidates":
            try:
                self.max_candidates = max(1, min(20, int(opt_val)))
                logger.info(f"Updated max_candidates to {self.max_candidates}")
            except ValueError:
                pass
        elif opt_name == "enginesource":
            val_lower = opt_val.lower()
            if val_lower in ["protected", "release"]:
                try:
                    self.wrapper.source_type = val_lower
                    self.wrapper.load_engine()
                    logger.info(f"Switched engine source to {val_lower}")
                except Exception as e:
                    logger.error(f"Failed to switch engine source: {e}")

    def handle_ucinewgame(self, args: List[str]):
        """Responds to 'ucinewgame' by resetting the internal board."""
        with self.lock:
            self.board = chess.Board()
        logger.info("New game started (board reset to standard startpos)")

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

            # Determine base position
            if pos_tokens[0].lower() == "startpos":
                self.board = chess.Board()
            elif pos_tokens[0].lower() == "fen":
                fen_str = " ".join(pos_tokens[1:])
                try:
                    self.board = chess.Board(fen_str)
                except ValueError as e:
                    logger.error(f"Invalid FEN string '{fen_str}': {e}. Falling back to startpos.")
                    self.board = chess.Board()
            else:
                logger.warning(f"Unrecognized position token: '{pos_tokens[0]}'")
                return

            # Apply move sequence
            for m_str in move_tokens:
                try:
                    move_obj = chess.Move.from_uci(m_str)
                    if move_obj in self.board.legal_moves:
                        self.board.push(move_obj)
                    else:
                        logger.warning(f"Illegal move '{m_str}' in move sequence for position: {self.board.fen()}")
                except ValueError:
                    logger.warning(f"Malformed move string '{m_str}' ignored.")

    def _execute_search(self, board_snapshot: chess.Board):
        """Worker method for computing move in background."""
        t0 = time.perf_counter()

        # Handle terminal / no legal moves
        if board_snapshot.is_game_over() or not list(board_snapshot.legal_moves):
            self.send_line("info string Position has no legal moves or is game over")
            self.send_line("bestmove (none)")
            return

        res = self.wrapper.select_move(board_snapshot, max_candidates=self.max_candidates)
        sel_uci = res.get("move_uci")
        latency_ms = res.get("latency_ms", (time.perf_counter() - t0) * 1000.0)
        score = res.get("score", 0.0)
        candidates = res.get("candidates_evaluated", [])

        # Validate legal move constraint
        if sel_uci:
            try:
                move_obj = chess.Move.from_uci(sel_uci)
                if move_obj not in board_snapshot.legal_moves:
                    logger.warning(f"Selected move {sel_uci} was illegal! Falling back to first legal move.")
                    sel_uci = list(board_snapshot.legal_moves)[0].uci()
            except ValueError:
                sel_uci = list(board_snapshot.legal_moves)[0].uci()
        else:
            legal = list(board_snapshot.legal_moves)
            sel_uci = legal[0].uci() if legal else "(none)"

        # Emit UCI evaluation info
        score_cp = int(score * 100) if isinstance(score, (int, float)) else 0
        info_line = (
            f"info depth 1 seldepth 1 time {int(latency_ms)} "
            f"nodes {len(candidates)} score cp {score_cp} pv {sel_uci}"
        )
        self.send_line(info_line)

        # Emit final UCI decision
        self.send_line(f"bestmove {sel_uci}")
        logger.info(f"Completed selection: {sel_uci} ({board_snapshot.san(chess.Move.from_uci(sel_uci)) if sel_uci != '(none)' else 'none'}) in {latency_ms:.1f}ms")

    def handle_go(self, args: List[str]):
        """Handles 'go [wtime ...] [btime ...] [movetime ...]'."""
        # Wait for any previous search to terminate cleanly
        if self.search_thread and self.search_thread.is_alive():
            self.stop_signal.set()
            self.search_thread.join(timeout=1.0)

        self.stop_signal.clear()
        with self.lock:
            board_copy = self.board.copy()

        # Launch search asynchronously to remain responsive to 'stop' and 'quit'
        self.search_thread = threading.Thread(
            target=self._execute_search,
            args=(board_copy,),
            name="MosaicUciSearchThread",
            daemon=True,
        )
        self.search_thread.start()

    def handle_stop(self, args: List[str]):
        """Handles 'stop' command."""
        self.stop_signal.set()
        if self.search_thread and self.search_thread.is_alive():
            self.search_thread.join(timeout=0.5)

    def run_loop(self):
        """Main standard-input command event loop."""
        logger.info("Entering UCI command loop (awaiting GUI commands)")
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    # EOF encountered (GUI closed pipe)
                    logger.info("EOF detected on stdin. Terminating cleanly.")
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
                    logger.info("Received quit command. Exiting.")
                    break
                else:
                    logger.debug(f"Ignored unsupported UCI command: {cmd}")

            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt received. Exiting.")
                break
            except Exception as e:
                logger.error(f"Unexpected error in UCI loop: {e}", exc_info=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description="MOSAIC v1.0.0 UCI Protocol Adapter")
    parser.add_argument(
        "--source",
        choices=["protected", "release"],
        default="protected",
        help="Engine source layout to load (default: protected).",
    )
    parser.add_argument(
        "--engine-dir",
        type=Path,
        default=None,
        help="Custom engine directory override.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=PROJECT_ROOT / "integrations" / "uci" / "mosaic_uci.log",
        help="File path for error and diagnostic logging.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable detailed debug logging to stderr.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    UciLogger.setup(log_file=args.log_file, debug=args.debug)
    logger.info("==================================================")
    logger.info("Starting MOSAIC v1.0.0 UCI Adapter")
    logger.info("==================================================")

    try:
        wrapper = MosaicEngineWrapper(source_type=args.source, custom_dir=args.engine_dir)
        handler = MosaicUciHandler(wrapper)
        handler.run_loop()
    except Exception as e:
        logger.critical(f"Fatal error initializing MOSAIC UCI adapter: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
