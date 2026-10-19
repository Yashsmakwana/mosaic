"""Robust PGN parser extracting games, moves, clocks, and position sequences."""

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
import chess.pgn
from pydantic import BaseModel, Field

from mosaic.board.position import BoardPosition
from mosaic.utils.hashing import generate_id
from mosaic.utils.logging import get_logger

logger = get_logger("board.parser")


class ParsedGamePosition(BaseModel):
    """A position sampled from a parsed PGN game with full context."""

    game_id: str
    position_id: str
    ply: int
    fen: str
    played_move: Optional[str] = None  # UCI format, e.g. "e2e4"
    move_san: Optional[str] = None     # SAN format, e.g. "e4"
    move_history: List[str] = Field(default_factory=list)  # Prior UCI moves
    white_clock: Optional[float] = None
    black_clock: Optional[float] = None


class ParsedGame(BaseModel):
    """Complete metadata and sequence representation of a parsed PGN game."""

    game_id: str
    event: Optional[str] = None
    site: Optional[str] = None
    date: Optional[str] = None
    round: Optional[str] = None
    white: Optional[str] = None
    black: Optional[str] = None
    result: Optional[str] = None
    white_elo: Optional[int] = None
    black_elo: Optional[int] = None
    time_control: Optional[str] = None
    eco: Optional[str] = None
    positions: List[ParsedGamePosition] = Field(default_factory=list)


class PGNParser:
    """Parses PGN files or strings into structured game records."""

    def __init__(self, default_min_elo: Optional[int] = None) -> None:
        self.default_min_elo = default_min_elo

    def parse_file(self, pgn_path: Path) -> Iterator[ParsedGame]:
        """Streams parsed games from a PGN file."""
        if not pgn_path.exists():
            raise FileNotFoundError(f"PGN file not found: {pgn_path}")

        logger.info(f"Opening PGN file: {pgn_path}")
        with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
            game_idx = 0
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                game_idx += 1
                parsed = self._extract_game(game, source_file=pgn_path.name, index=game_idx)
                if parsed:
                    yield parsed

    def parse_string(self, pgn_text: str, source_name: str = "inline") -> Iterator[ParsedGame]:
        """Parses games from an in-memory PGN string."""
        import io
        f = io.StringIO(pgn_text)
        game_idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            game_idx += 1
            parsed = self._extract_game(game, source_file=source_name, index=game_idx)
            if parsed:
                yield parsed

    def _parse_clock(self, comment: str) -> Optional[float]:
        """Parses %clk comment like [%clk 1:30:00] or [%clk 0:05:22.4] into seconds."""
        import re
        match = re.search(r"\[%clk\s+([0-9:]+(?:\.[0-9]+)?)\]", comment)
        if not match:
            return None
        parts = match.group(1).split(":")
        try:
            if len(parts) == 3:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            elif len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
            elif len(parts) == 1:
                return float(parts[0])
        except ValueError:
            return None
        return None

    def _extract_game(self, game: chess.pgn.Game, source_file: str, index: int) -> Optional[ParsedGame]:
        headers = game.headers
        white_elo_raw = headers.get("WhiteElo", "")
        black_elo_raw = headers.get("BlackElo", "")
        white_elo = int(white_elo_raw) if white_elo_raw.isdigit() else None
        black_elo = int(black_elo_raw) if black_elo_raw.isdigit() else None

        if self.default_min_elo:
            if (white_elo and white_elo < self.default_min_elo) and (black_elo and black_elo < self.default_min_elo):
                return None

        # Deterministic game ID
        game_identifier = (
            f"{headers.get('White', 'W')}_{headers.get('Black', 'B')}_"
            f"{headers.get('Date', '????.??.??')}_{source_file}_{index}"
        )
        game_id = generate_id("game", game_identifier)

        positions: List[ParsedGamePosition] = []
        board = game.board()
        node = game
        ply = 0
        move_history: List[str] = []

        white_clock: Optional[float] = None
        black_clock: Optional[float] = None

        while node.variations:
            next_node = node.variation(0)
            move = next_node.move
            move_uci = move.uci()
            move_san = board.san(move)

            # Check for clock comment
            comment = next_node.comment
            parsed_clk = self._parse_clock(comment)
            if parsed_clk is not None:
                if board.turn == chess.WHITE:
                    white_clock = parsed_clk
                else:
                    black_clock = parsed_clk

            pos_obj = BoardPosition.from_board(board, ply=ply)
            positions.append(
                ParsedGamePosition(
                    game_id=game_id,
                    position_id=pos_obj.position_id,
                    ply=ply,
                    fen=pos_obj.fen,
                    played_move=move_uci,
                    move_san=move_san,
                    move_history=list(move_history),
                    white_clock=white_clock,
                    black_clock=black_clock,
                )
            )

            board.push(move)
            move_history.append(move_uci)
            ply += 1
            node = next_node

        # Add final terminal position (played_move = None)
        final_pos = BoardPosition.from_board(board, ply=ply)
        positions.append(
            ParsedGamePosition(
                game_id=game_id,
                position_id=final_pos.position_id,
                ply=ply,
                fen=final_pos.fen,
                played_move=None,
                move_san=None,
                move_history=list(move_history),
                white_clock=white_clock,
                black_clock=black_clock,
            )
        )

        return ParsedGame(
            game_id=game_id,
            event=headers.get("Event"),
            site=headers.get("Site"),
            date=headers.get("Date"),
            round=headers.get("Round"),
            white=headers.get("White"),
            black=headers.get("Black"),
            result=headers.get("Result"),
            white_elo=white_elo,
            black_elo=black_elo,
            time_control=headers.get("TimeControl"),
            eco=headers.get("ECO"),
            positions=positions,
        )
