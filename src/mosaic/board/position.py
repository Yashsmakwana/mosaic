"""Position data structure and state representation."""

from typing import List, Optional
import chess
from pydantic import BaseModel, Field

from mosaic.utils.hashing import hash_fen


class BoardPosition(BaseModel):
    """Immutable representation of a board state in a game."""

    position_id: str = Field(description="Deterministic 16-char hash of the FEN string")
    fen: str = Field(description="Standard FEN representation")
    ply: int = Field(ge=0, description="Ply count from starting position (0-indexed)")
    turn: str = Field(description="'white' or 'black'")
    halfmove_clock: int = Field(ge=0, description="Halfmove clock for 50-move rule")
    fullmove_number: int = Field(ge=1, description="Fullmove number")
    legal_moves: List[str] = Field(description="All legal moves in UCI format (e.g. 'e2e4')")
    is_check: bool = Field(description="True if the side to move is currently in check")
    is_game_over: bool = Field(description="True if checkmate, stalemate, or draw")
    castling_rights: str = Field(description="FEN castling availability string, e.g. 'KQkq' or '-'")
    ep_square: Optional[str] = Field(default=None, description="En passant square or None")

    @classmethod
    def from_board(cls, board: chess.Board, ply: int = 0) -> "BoardPosition":
        """Instantiates BoardPosition directly from a python-chess Board object."""
        fen = board.fen()
        legal_uci = [m.uci() for m in board.legal_moves]
        ep = chess.square_name(board.ep_square) if board.ep_square is not None else None

        return cls(
            position_id=hash_fen(fen),
            fen=fen,
            ply=ply,
            turn="white" if board.turn == chess.WHITE else "black",
            halfmove_clock=board.halfmove_clock,
            fullmove_number=board.fullmove_number,
            legal_moves=legal_uci,
            is_check=board.is_check(),
            is_game_over=board.is_game_over(),
            castling_rights=board.castling_xfen(),
            ep_square=ep,
        )

    def to_chess_board(self) -> chess.Board:
        """Constructs a python-chess Board instance."""
        return chess.Board(self.fen)
